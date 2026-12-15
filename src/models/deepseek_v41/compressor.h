#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace infernix::models::deepseek_v41 {

class CompressorBlock {
public:
    CompressorBlock(Weight values, const Weight* logits, Tensor norm, std::int32_t ratio,
                    float eps);

    void execute(const Tensor& input, const Tensor& positions, const Tensor& sequences,
                 const Tensor* old_values, const Tensor* old_logits, Tensor& values, Tensor* logits,
                 Tensor& latent, cudaStream_t stream,
                 bool fast = false) const; // fast: decode_layer_fast projections (bitwise)

private:
    Weight values_;
    std::optional<Weight> logits_;
    Tensor norm_;
    std::int32_t ratio_;
    float eps_;
};

} // namespace infernix::models::deepseek_v41

#include "models/deepseek_v41/compressor.h"

#include "infernix/ops/latent_compress.h"
#include "infernix/ops/projection_fp32.h"
#include "models/deepseek_v41/decode_layer_fast.h"

#include <cmath>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

void projection(const Weight& weight, int rows, int columns) {
    if (weight.qtype != QType::FP32 || weight.layout != QuantLayout::Contiguous ||
        weight.k != columns || weight.n != rows || rows <= 0 || columns <= 0 ||
        weight.qdata == nullptr) {
        throw std::invalid_argument("DeepSeek compressor: expected original native FP32 weight");
    }
}

} // namespace

CompressorBlock::CompressorBlock(Weight values, const Weight* logits, Tensor norm,
                                 std::int32_t ratio, float eps)
    : values_(values), logits_(logits == nullptr ? std::nullopt : std::optional<Weight>(*logits)),
      norm_(norm), ratio_(ratio), eps_(eps) {
    projection(values_, values_.n, values_.k);
    if (values_.n > 512 || (ratio != 1 && ratio != 2) || (ratio == 2) != logits_.has_value() ||
        !std::isfinite(eps) || eps <= 0 || norm.data == nullptr || norm.dtype != DType::FP32 ||
        norm.ne[0] != values_.n || norm.ne[1] != 1 || norm.ne[2] != 1 || norm.ne[3] != 1 ||
        !norm.is_contiguous()) {
        throw std::invalid_argument("DeepSeek compressor: invalid geometry, norm or ratio");
    }
    if (logits_) { projection(*logits_, values_.n, values_.k); }
}

void CompressorBlock::execute(const Tensor& input, const Tensor& positions, const Tensor& sequences,
                              const Tensor* old_values, const Tensor* old_logits, Tensor& values,
                              Tensor* logits, Tensor& latent, cudaStream_t stream,
                              bool fast, bool projected) const {
    if (input.dtype != DType::BF16 || input.ne[0] != values_.k || input.ne[1] <= 0 ||
        input.ne[2] != 1 || input.ne[3] != 1 || (ratio_ == 2) != (logits != nullptr) ||
        (ratio_ == 1 && (old_values != nullptr || old_logits != nullptr)) ||
        (ratio_ == 2 && (old_values == nullptr || old_logits == nullptr))) {
        throw std::invalid_argument("DeepSeek compressor: malformed execution operands");
    }
    if (!projected && (!fast || !fast::projection_f32(input, values_, values, stream))) {
        ops::projection_fp32(input, values_, values, stream);
    }
    if (!projected && logits_ &&
        (!fast || !fast::projection_f32(input, *logits_, *logits, stream))) {
        ops::projection_fp32(input, *logits_, *logits, stream);
    }
    ops::latent_compress(values, logits, norm_, positions, sequences, ratio_, old_values,
                         old_logits, eps_, latent, stream);
}

} // namespace infernix::models::deepseek_v41

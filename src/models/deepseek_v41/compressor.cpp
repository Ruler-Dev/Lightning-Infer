#include "models/deepseek_v41/compressor.h"

#include "infernix/ops/latent_compress.h"
#include "infernix/ops/projection_fp32.h"
#include "models/deepseek_v41/decode_layer_fast.h"

#include "core/device.h"

#include <algorithm>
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

int CompressorBlock::prompt(const Tensor& input, const Tensor& positions, const Tensor& sequences,
                            const Tensor& zero, int begin, Tensor& values, Tensor* logits,
                            Tensor* old_values, Tensor* old_logits, Tensor& latent,
                            Tensor& cache, cudaStream_t stream) const {
    const int n = input.ne[1], width = values_.n;
    if (begin < 0 || n <= 0 || begin > INT32_MAX - n ||
        cache.dtype != DType::BF16 || !cache.data || cache.ne[0] != width ||
        cache.ne[1] < (begin + n) / ratio_ || cache.ne[2] != 1 || cache.ne[3] != 1 ||
        !cache.is_contiguous() || !latent.is_contiguous() || values.ne[1] != n ||
        values.ne[0] != width || (ratio_ == 2 && (!old_values || old_values->ne[1] != 2))) {
        throw std::invalid_argument("DeepSeek compressor: invalid prompt tile");
    }
    execute(input, positions, sequences, old_values, old_logits, values, logits,
            latent, stream, false, true);
    if (ratio_ == 2) {
        for (int i = (std::max)(0, n - 2); i < n; ++i) {
            ops::paired_ring_write(values.slice(1, i, 1), logits->slice(1, i, 1),
                                   positions.slice(0, i, 1), sequences.slice(0, i, 1),
                                   zero, *old_values, *old_logits, stream);
        }
    }
    const int first = begin / ratio_, count = (begin + n) / ratio_ - first;
    if (!count) { return 0; }
    // A group completes on its last token, even if it started in the previous tile.
    const std::size_t bytes = std::size_t(width) * 2;
    const auto offset = (first + 1) * ratio_ - 1 - begin;
    CUDA_CHECK(cudaMemcpy2DAsync(cache.slice(1, first, count).data, bytes,
                                 static_cast<const std::byte*>(latent.data) + offset * bytes,
                                 ratio_ * bytes, bytes, count, cudaMemcpyDeviceToDevice, stream));
    return count;
}

} // namespace infernix::models::deepseek_v41

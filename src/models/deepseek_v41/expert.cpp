#include "models/deepseek_v41/expert.h"

#include "infernix/ops/moe_gates.h"
#include "infernix/ops/projection_fp32.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

void matrix(const Tensor& value, DType dtype, int width, int tokens) {
    if (value.data == nullptr || value.dtype != dtype || value.ne[0] != width ||
        value.ne[1] != tokens || tokens <= 0 || value.ne[2] != 1 || value.ne[3] != 1 ||
        !value.is_contiguous() || reinterpret_cast<std::uintptr_t>(value.data) % 16 != 0) {
        throw std::invalid_argument("DeepSeek expert: expected aligned contiguous matrix");
    }
}

void stored(const Weight& weight) {
    if (!is_gguf(weight.qtype) || weight.layout != QuantLayout::GgufBlocks ||
        weight.qdata == nullptr || weight.n <= 0 || weight.k <= 0) {
        throw std::invalid_argument("DeepSeek expert: expected original GGUF matrix");
    }
}

} // namespace

ExpertBlock::ExpertBlock(Weight gate, Weight up, Weight down, float limit)
    : gate_(gate), up_(up), down_(down), limit_(limit) {
    stored(gate_);
    stored(up_);
    stored(down_);
    if (gate_.n != up_.n || gate_.k != up_.k || down_.n != gate_.k || down_.k != gate_.n ||
        gate_.n > std::numeric_limits<int>::max() / 2 || gate_.k % 8 != 0 || gate_.n % 8 != 0 ||
        !std::isfinite(limit_) || limit_ <= 0) {
        throw std::invalid_argument("DeepSeek expert: inconsistent geometry or SwiGLU limit");
    }
}

void ExpertBlock::execute(const Tensor& input, Tensor& gate_up, Tensor& activation, Tensor& output,
                          cudaStream_t stream) const {
    const int tokens = input.ne[1], width = gate_.n, hidden = gate_.k;
    matrix(input, DType::BF16, hidden, tokens);
    matrix(gate_up, DType::FP32, 2 * width, tokens);
    matrix(activation, DType::BF16, width, tokens);
    matrix(output, DType::FP32, hidden, tokens);
    for (int token = 0; token < tokens; ++token) {
        Tensor row(static_cast<std::byte*>(input.data) + std::int64_t(token) * hidden * 2,
                   DType::BF16, {hidden, 1});
        auto* projected = static_cast<float*>(gate_up.data) + std::int64_t(token) * 2 * width;
        Tensor gate(projected, DType::FP32, {width, 1}),
            up(projected + width, DType::FP32, {width, 1});
        ops::projection_fp32(row, gate_, gate, stream);
        ops::projection_fp32(row, up_, up, stream);
    }
    ops::clamped_swiglu(gate_up, limit_, nullptr, 1, activation, stream);
    ops::projection_fp32(activation, down_, output, stream);
}

} // namespace infernix::models::deepseek_v41

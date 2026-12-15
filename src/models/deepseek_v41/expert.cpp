#include "models/deepseek_v41/expert.h"

#include "models/deepseek_v41/ds4_experts.h"

#include "core/device.h"

#include "infernix/ops/moe_gates.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/gguf_decode_fast/gemv_v2.h"
#include "ops/gguf_decode_fast/projection.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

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

ExpertBlock::ExpertBlock(Weight gate, Weight up, Weight down, float limit, bool fast_projection)
    : gate_(gate), up_(up), down_(down), limit_(limit), fast_projection_(fast_projection) {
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
                          cudaStream_t stream, int gemv_v2_mode, bool batch_columns) const {
    if (gemv_v2_mode < 0 || gemv_v2_mode > 2) {
        throw std::invalid_argument("DeepSeek expert: GEMV v2 mode must be 0, 1 or 2");
    }
    const int tokens = input.ne[1], width = gate_.n, hidden = gate_.k;
    matrix(input, DType::BF16, hidden, tokens);
    matrix(gate_up, DType::FP32, 2 * width, tokens);
    matrix(activation, DType::BF16, width, tokens);
    matrix(output, DType::FP32, hidden, tokens);
    // INFERNIX_DEEPSEEK_DS4_EXPERTS=1: ds4 Q8_1 integer-dot kernels (not bitwise; see
    // ds4_experts.h). The gate_up scratch [2W, T] FP32 doubles as their Q8_1 workspace.
    // A single T=1 expert stays on GEMV v2 when it is on (measured equal or faster alone; the
    // ds4 gain at T=1 comes from running a layer's experts together, see program.cpp).
    if (ds4_experts_enabled() && tokens <= 48 && (tokens > 1 || gemv_v2_mode == 0) &&
        ds4_experts_supported(gate_, down_)) {
        const Ds4ExpertWeights one{&gate_, &up_, &down_};
        std::vector<Ds4ExpertWeights> columns(static_cast<std::size_t>(tokens), one);
        if (ds4_routed_experts(input, columns, 1, nullptr, limit_, gate_up.data,
                               std::size_t(gate_up.bytes()), output, stream)) {
            return;
        }
    }
    const auto project = [&](const Tensor& source, const Weight& weight, Tensor& target) {
        const bool shape =
            (weight.n == 2304 && weight.k == 5120) || (weight.n == 5120 && weight.k == 2304);
        const bool format = weight.qtype == QType::GGUF_IQ1_M ||
                            weight.qtype == QType::GGUF_IQ2_XXS ||
                            weight.qtype == QType::GGUF_IQ2_XS || weight.qtype == QType::GGUF_Q5_K;
        const bool measured = source.ne[1] > 1 || weight.qtype == QType::GGUF_IQ1_M ||
                              weight.qtype == QType::GGUF_IQ2_XS ||
                              (weight.qtype == QType::GGUF_Q5_K && weight.n == 5120);
        if (fast_projection_ && shape && format && measured && source.ne[1] <= 6 &&
            ops::detail::try_gguf_projection_fp32(source, weight, target, stream, false)) {
            return;
        }
        ops::projection_fp32(source, weight, target, stream);
    };
    if (tokens == 1 && gemv_v2_mode != 0) {
        const auto mode = static_cast<ops::detail::GemvV2Mode>(gemv_v2_mode);
        auto* projected = static_cast<float*>(gate_up.data);
        Tensor gate(projected, DType::FP32, {width, 1}),
            up(projected + width, DType::FP32, {width, 1});
        const ops::detail::GgufGemvProblem both[] = {{&gate_, &input, &gate}, {&up_, &input, &up}};
        if (!ops::detail::try_gguf_gemv_v2_grouped(both, stream, mode)) {
            project(input, gate_, gate);
            project(input, up_, up);
        }
        ops::clamped_swiglu(gate_up, limit_, nullptr, 1, activation, stream);
        if (!ops::detail::try_gguf_gemv_v2(activation, down_, output, stream, mode)) {
            project(activation, down_, output);
        }
        return;
    }
    if (batch_columns && tokens > 1 && tokens <= 6 && hidden >= width) {
        // gate [W, T] and up [W, T] land in `output` (hidden >= W) and are interleaved into the
        // per-column [gate | up] layout of gate_up; exact copies, same projections per column.
        Tensor staged(output.data, DType::FP32, {width, tokens});
        const auto pitch = std::size_t(2) * width * sizeof(float);
        for (const auto* weight : {&gate_, &up_}) {
            project(input, *weight, staged);
            auto* target = static_cast<float*>(gate_up.data) + (weight == &up_ ? width : 0);
            CUDA_CHECK(cudaMemcpy2DAsync(target, pitch, staged.data,
                                         std::size_t(width) * sizeof(float),
                                         std::size_t(width) * sizeof(float), tokens,
                                         cudaMemcpyDeviceToDevice, stream));
        }
        ops::clamped_swiglu(gate_up, limit_, nullptr, 1, activation, stream);
        project(activation, down_, output);
        return;
    }
    for (int token = 0; token < tokens; ++token) {
        Tensor row(static_cast<std::byte*>(input.data) + std::int64_t(token) * hidden * 2,
                   DType::BF16, {hidden, 1});
        auto* projected = static_cast<float*>(gate_up.data) + std::int64_t(token) * 2 * width;
        Tensor gate(projected, DType::FP32, {width, 1}),
            up(projected + width, DType::FP32, {width, 1});
        project(row, gate_, gate);
        project(row, up_, up);
    }
    ops::clamped_swiglu(gate_up, limit_, nullptr, 1, activation, stream);
    project(activation, down_, output);
}

} // namespace infernix::models::deepseek_v41

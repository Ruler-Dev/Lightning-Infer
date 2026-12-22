#include "models/deepseek_v41/ds4_experts.h"

#include "ds4/ds4_routed_experts.cuh"

#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

namespace k = infernix::third_party::ds4;

std::optional<k::Format> format_of(QType type) {
    switch (type) {
    case QType::GGUF_IQ1_M: return k::Format::IQ1_M;
    case QType::GGUF_IQ2_XXS: return k::Format::IQ2_XXS;
    case QType::GGUF_IQ2_XS: return k::Format::IQ2_XS;
    case QType::GGUF_Q8_0: return k::Format::Q8_0;
    default: return std::nullopt;
    }
}

std::size_t align256(std::size_t value) { return (value + 255) & ~std::size_t(255); }

template <k::Format F, bool PackedSigns>
void launch_gate_up(dim3 grid, const k::Assignments& a, const block_q8_1* xq, const float* weights,
                    block_q8_1* midq, int hidden, int width, int top_k, float limit, cudaStream_t s) {
    k::gate_up_mid_q8_1<F, PackedSigns><<<grid, 256, 0, s>>>(
        a, xq, weights, midq, nullptr, hidden, width, top_k, limit);
}

template <k::Format F, bool SUM, bool PackedSigns>
void launch_down(int tokens, const k::Assignments& a, const block_q8_1* midq, float* out, int hidden,
                 int width, int top_k, cudaStream_t s) {
    // ds4 uses 8 rows per half-warp (64 rows per CTA); with few tokens that is only
    // hidden / 64 CTAs. One row per half-warp (8 per CTA) measured 1.5-2x faster at T=1 on
    // both GPUs; INFERNIX_DEEPSEEK_DS4_DOWN_ROWS = 1 | 2 | 4 | 8 overrides it.
    static const int rows = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_DS4_DOWN_ROWS");
        const int r = v ? std::atoi(v) : 0;
        return r == 1 || r == 2 || r == 4 || r == 8 ? r : 0;
    }();
    const int r = rows ? rows : 1; // measured best on both GPUs for T = 1..6
    const dim3 grid((hidden + 8 * r - 1) / (8 * r), tokens);
    switch (r) {
    case 1: k::down_sum_q8_1<F, 1, SUM, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width, top_k); break;
    case 2: k::down_sum_q8_1<F, 2, SUM, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width, top_k); break;
    case 4: k::down_sum_q8_1<F, 4, SUM, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width, top_k); break;
    default: k::down_sum_q8_1<F, 8, SUM, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width, top_k); break;
    }
}

template <typename Fn> bool dispatch(k::Format f, Fn&& fn) {
    switch (f) {
    case k::Format::IQ1_M: fn.template operator()<k::Format::IQ1_M>(); return true;
    case k::Format::IQ2_XXS: k::dispatch_iq2_xxs(fn); return true;
    case k::Format::IQ2_XS: fn.template operator()<k::Format::IQ2_XS>(); return true;
    case k::Format::Q2_K: fn.template operator()<k::Format::Q2_K>(); return true;
    case k::Format::Q8_0: fn.template operator()<k::Format::Q8_0>(); return true;
    }
    return false;
}

bool stored(const Weight& w) {
    return w.layout == QuantLayout::GgufBlocks && w.qdata != nullptr &&
           (reinterpret_cast<std::uintptr_t>(w.qdata) & 3U) == 0;
}

} // namespace

std::size_t ds4_experts_workspace_bytes(int hidden, int width, int tokens, int top_k) {
    return align256(std::size_t(tokens) * (hidden / QK8_1) * sizeof(block_q8_1)) +
           align256(std::size_t(tokens) * top_k * (width / QK8_1) * sizeof(block_q8_1));
}

bool ds4_experts_supported(const Weight& gate, const Weight& down) {
    return format_of(gate.qtype).has_value() && format_of(down.qtype).has_value() &&
           gate.k % 256 == 0 && gate.n % 256 == 0 && down.n == gate.k && down.k == gate.n;
}

namespace {

bool run(const Tensor& input, std::span<const Ds4ExpertWeights> experts, int top_k,
         const float* weights, float limit, void* workspace, std::size_t workspace_bytes,
         Tensor* output, std::span<Tensor* const> columns, cudaStream_t stream) {
    if (experts.empty() || top_k <= 0 || experts.size() % top_k != 0 ||
        experts.size() > std::size_t(k::kMaxAssignments)) {
        return false;
    }
    const int tokens = int(experts.size() / top_k);
    const Weight& g0 = *experts[0].gate;
    const Weight& d0 = *experts[0].down;
    const int width = g0.n, hidden = g0.k;
    if (!ds4_experts_supported(g0, d0)) { return false; }
    const auto fg = format_of(g0.qtype), fd = format_of(d0.qtype);
    k::Assignments a{};
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const auto& e = experts[i];
        if (e.up->qtype != g0.qtype || e.gate->qtype != g0.qtype || e.down->qtype != d0.qtype ||
            e.gate->n != width || e.gate->k != hidden || e.up->n != width || e.up->k != hidden ||
            e.down->n != hidden || e.down->k != width || !stored(*e.gate) || !stored(*e.up) ||
            !stored(*e.down)) {
            return false;
        }
        a.gate[i] = e.gate->qdata;
        a.up[i]   = e.up->qdata;
        a.down[i] = e.down->qdata;
    }
    if (output) {
        if (output->dtype != DType::FP32 || output->ne[0] != hidden || output->ne[1] != tokens ||
            !output->is_contiguous()) {
            return false;
        }
    } else {
        if (columns.size() != experts.size()) { return false; }
        for (std::size_t i = 0; i < columns.size(); ++i) {
            const Tensor& c = *columns[i];
            if (c.dtype != DType::FP32 || c.ne[0] != hidden || c.ne[1] != 1 || c.data == nullptr) {
                return false;
            }
            a.out[i] = static_cast<float*>(c.data);
        }
    }
    if (input.dtype != DType::BF16 || input.ne[0] != hidden || input.ne[1] != tokens ||
        !input.is_contiguous() || width % 64 != 0 ||
        workspace_bytes < ds4_experts_workspace_bytes(hidden, width, tokens, top_k)) {
        return false;
    }
    auto* xq   = static_cast<block_q8_1*>(workspace);
    auto* midq = reinterpret_cast<block_q8_1*>(
        static_cast<std::byte*>(workspace) +
        align256(std::size_t(tokens) * (hidden / QK8_1) * sizeof(block_q8_1)));
    k::quantize_bf16_q8_1<<<dim3((hidden + 255) / 256, tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data), xq, hidden);
    const dim3 grid(width / 64, unsigned(experts.size()));
    dispatch(*fg, [&]<k::Format F, bool PackedSigns = false>() {
        launch_gate_up<F, PackedSigns>(grid, a, xq, weights, midq, hidden, width, top_k, limit, stream);
    });
    dispatch(*fd, [&]<k::Format F, bool PackedSigns = false>() {
        if (output) {
            launch_down<F, true, PackedSigns>(tokens, a, midq, static_cast<float*>(output->data),
                                          hidden, width, top_k, stream);
        } else {
            launch_down<F, false, PackedSigns>(tokens, a, midq, nullptr, hidden, width, top_k, stream);
        }
    });
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("DeepSeek ds4 experts launch: ") + cudaGetErrorString(err));
    }
    return true;
}

} // namespace

bool ds4_routed_experts(const Tensor& input, std::span<const Ds4ExpertWeights> experts, int top_k,
                        const float* weights, float limit, void* workspace,
                        std::size_t workspace_bytes, Tensor& output, cudaStream_t stream) {
    return run(input, experts, top_k, weights, limit, workspace, workspace_bytes, &output, {},
               stream);
}

bool ds4_expert_columns(const Tensor& input, std::span<const Ds4ExpertWeights> experts,
                        std::span<Tensor* const> columns, float limit, void* workspace,
                        std::size_t workspace_bytes, cudaStream_t stream) {
    return run(input, experts, int(experts.size()), nullptr, limit, workspace, workspace_bytes,
               nullptr, columns, stream);
}

bool ds4_experts_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_DS4_EXPERTS");
        return v != nullptr && std::strcmp(v, "0") != 0 && *v != '\0';
    }();
    return enabled;
}

} // namespace infernix::models::deepseek_v41

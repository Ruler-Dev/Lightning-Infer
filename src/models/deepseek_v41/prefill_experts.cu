#include "models/deepseek_v41/prefill_experts.h"

#include "ds4/ds4_grouped_experts.cuh"

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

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

template <typename Fn> void dispatch(k::Format f, Fn&& fn) {
    switch (f) {
    case k::Format::IQ1_M: fn.template operator()<k::Format::IQ1_M>(); return;
    case k::Format::IQ2_XXS: k::dispatch_iq2_xxs(fn); return;
    case k::Format::IQ2_XS: fn.template operator()<k::Format::IQ2_XS>(); return;
    case k::Format::Q8_0: fn.template operator()<k::Format::Q8_0>(); return;
    default: throw std::logic_error("DeepSeek prefill grouped experts: format");
    }
}

void check_launch(const char* what) {
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("DeepSeek prefill ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

template <k::Format F, bool PackedSigns, int NC, bool FullDot = false>
void launch_gate_up(const k::GroupedArgs& a, int tiles, const block_q8_1* xq, block_q8_1* midq,
                    int hidden, int width, float limit, cudaStream_t s) {
    const dim3 grid(width / 64, unsigned(tiles));
    k::gate_up_grouped<F, NC, FullDot, PackedSigns><<<grid, 256, 0, s>>>(a, xq, midq, hidden, width, limit);
}

template <k::Format F, bool PackedSigns, int NC, bool FullDot = false>
void launch_down(const k::GroupedArgs& a, int tiles, const block_q8_1* midq, float* out,
                 int hidden, int width, int rows, cudaStream_t s) {
    const dim3 grid((hidden + 8 * rows - 1) / (8 * rows), unsigned(tiles));
    switch (rows) {
    case 1: k::down_grouped<F, 1, NC, FullDot, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width); break;
    case 2: k::down_grouped<F, 2, NC, FullDot, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width); break;
    default: k::down_grouped<F, 4, NC, FullDot, PackedSigns><<<grid, 128, 0, s>>>(a, midq, out, hidden, width); break;
    }
}

__global__ void gather_columns_kernel(const std::byte* source, std::int64_t source_pitch,
                                      std::byte* target, std::int64_t target_pitch,
                                      std::int64_t words, const std::int32_t* columns) {
    const auto column = blockIdx.y;
    const auto* from  = reinterpret_cast<const std::uint32_t*>(
        source + std::int64_t(columns[column]) * source_pitch);
    auto* to = reinterpret_cast<std::uint32_t*>(target + std::int64_t(column) * target_pitch);
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < words;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        to[index] = from[index];
    }
}

__global__ void routed_combine_kernel(float* result, const float* rows, const float* weights,
                                      const std::int32_t* slots, int hidden, int columns,
                                      int top_k) {
    const auto elements = std::int64_t(hidden) * columns;
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto column  = static_cast<int>(index / hidden);
        const auto feature = index % hidden;
        float sum          = result[index];
        for (int rank = 0; rank < top_k; ++rank) {
            const auto route  = column * top_k + rank;
            const float value = rows[std::int64_t(slots[route]) * hidden + feature];
            // manifold_hc_post(S=1, comb=1): fmaf(1, old, RN(post * x)) == RN(old + RN(post * x)).
            sum = __fadd_rn(sum, __fmul_rn(weights[route], value));
        }
        result[index] = sum;
    }
}

} // namespace

bool prefill_grouped_supported(const Weight& gate, const Weight& up, const Weight& down) {
    return format_of(gate.qtype).has_value() && format_of(down.qtype).has_value() &&
           up.qtype == gate.qtype && gate.layout == QuantLayout::GgufBlocks &&
           up.layout == QuantLayout::GgufBlocks && down.layout == QuantLayout::GgufBlocks &&
           gate.k % 256 == 0 && gate.n % 256 == 0 && up.n == gate.n && up.k == gate.k &&
           down.n == gate.k && down.k == gate.n && gate.qdata && up.qdata && down.qdata &&
           (reinterpret_cast<std::uintptr_t>(gate.qdata) & 3U) == 0 &&
           (reinterpret_cast<std::uintptr_t>(up.qdata) & 3U) == 0 &&
           (reinterpret_cast<std::uintptr_t>(down.qdata) & 3U) == 0;
}

std::size_t prefill_q8_bytes(int hidden, int columns) {
    return std::size_t(columns) * (hidden / QK8_1) * sizeof(block_q8_1);
}

std::size_t prefill_mid_bytes(int width, int rows) {
    return std::size_t(rows) * (width / QK8_1) * sizeof(block_q8_1);
}

void prefill_quantize_input(const void* input_bf16, int hidden, int columns, void* xq,
                            cudaStream_t stream) {
    if (!columns) { return; }
    if (hidden % 256 != 0 || columns < 0 || columns > 65535) {
        throw std::invalid_argument("DeepSeek prefill quantize: extent");
    }
    k::quantize_bf16_q8_1<<<dim3((hidden + 255) / 256, unsigned(columns)), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16), static_cast<block_q8_1*>(xq), hidden);
    check_launch("quantize");
}

bool prefill_grouped_shape_supported(int tile_tokens, int down_rows) {
    return (tile_tokens == 4 || tile_tokens == 8) &&
           (down_rows == 1 || down_rows == 2 || down_rows == 4);
}

void prefill_grouped_experts(const PrefillGroupedLaunch& launch, const void* xq, void* mid,
                             float* out, int hidden, int width, float limit, int tile_tokens,
                             int down_rows, cudaStream_t stream) {
    if (launch.tiles <= 0) { return; }
    const auto fg = format_of(launch.gate_format), fd = format_of(launch.down_format);
    if (!fg || !fd || hidden % 256 != 0 || width % 256 != 0 || launch.tiles > 65535 ||
        !prefill_grouped_shape_supported(tile_tokens, down_rows)) {
        throw std::invalid_argument("DeepSeek prefill grouped experts: unsupported launch");
    }
    k::GroupedArgs a{launch.tile_expert, launch.tile_row,  launch.tile_rows, launch.row_column,
                     launch.gate,        launch.up,        launch.down,      launch.tile_begin};
    const auto* q   = static_cast<const block_q8_1*>(xq);
    auto* midq      = static_cast<block_q8_1*>(mid);
    // Startup-only experiment. A fixed dot length lets nvcc remove j < n from
    // every unrolled dp4a group. Limit code growth to the four-token IQ kernels.
    static const int full_dot = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_EM_FULL_DOT");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    const bool imma = tile_tokens == 8 && k::imma_enabled();
    dispatch(*fg, [&]<k::Format F, bool PackedSigns = false>() {
        if constexpr (F != k::Format::Q8_0) {
            if (imma) {
                k::imma_grouped<F, true, PackedSigns>
                    <<<dim3(width / 32, launch.tiles), 256, 0, stream>>>(
                        a, q, midq, nullptr, hidden, width, limit);
                return;
            }
            if (tile_tokens == 4 && (full_dot & 1)) {
                launch_gate_up<F, PackedSigns, 4, true>(a, launch.tiles, q, midq, hidden, width, limit, stream);
                return;
            }
        }
        if (tile_tokens == 4) {
            launch_gate_up<F, PackedSigns, 4>(a, launch.tiles, q, midq, hidden, width, limit, stream);
        } else {
            launch_gate_up<F, PackedSigns, 8>(a, launch.tiles, q, midq, hidden, width, limit, stream);
        }
    });
    dispatch(*fd, [&]<k::Format F, bool PackedSigns = false>() {
        if constexpr (F != k::Format::Q8_0) {
            if (imma) {
                k::imma_grouped<F, false, PackedSigns>
                    <<<dim3(hidden / 32, launch.tiles), 256, 0, stream>>>(
                        a, midq, nullptr, out, width, hidden, 0.0F);
                return;
            }
            if (tile_tokens == 4 && (full_dot & 2)) {
                launch_down<F, PackedSigns, 4, true>(a, launch.tiles, midq, out, hidden, width, down_rows, stream);
                return;
            }
        }
        if (tile_tokens == 4) {
            launch_down<F, PackedSigns, 4>(a, launch.tiles, midq, out, hidden, width, down_rows, stream);
        } else {
            launch_down<F, PackedSigns, 8>(a, launch.tiles, midq, out, hidden, width, down_rows, stream);
        }
    });
    check_launch("grouped experts");
}

void prefill_gather_columns(const void* source, std::size_t source_pitch, void* target,
                            std::size_t target_pitch, std::size_t column_bytes,
                            const std::int32_t* columns, int count, cudaStream_t stream) {
    if (!count) { return; }
    if (!source || !target || !columns || count < 0 || count > 65535 || column_bytes % 4 != 0 ||
        source_pitch % 4 != 0 || target_pitch % 4 != 0) {
        throw std::invalid_argument("DeepSeek prefill gather: extent");
    }
    const auto words = std::int64_t(column_bytes / 4);
    const unsigned blocks = unsigned(std::min<std::int64_t>((words + 255) / 256, 64));
    gather_columns_kernel<<<dim3(blocks, unsigned(count)), 256, 0, stream>>>(
        static_cast<const std::byte*>(source), std::int64_t(source_pitch),
        static_cast<std::byte*>(target), std::int64_t(target_pitch), words, columns);
    check_launch("gather");
}

void prefill_routed_combine(float* result, const float* rows, const float* weights,
                            const std::int32_t* slots, int hidden, int columns, int top_k,
                            cudaStream_t stream) {
    if (!columns) { return; }
    if (!result || !rows || !weights || !slots || hidden <= 0 || columns < 0 || top_k <= 0) {
        throw std::invalid_argument("DeepSeek prefill combine: extent");
    }
    const auto elements = std::int64_t(hidden) * columns;
    const auto blocks   = static_cast<unsigned>(std::min<std::int64_t>((elements + 255) / 256, 8192));
    routed_combine_kernel<<<blocks, 256, 0, stream>>>(result, rows, weights, slots, hidden,
                                                      columns, top_k);
    check_launch("combine");
}

} // namespace infernix::models::deepseek_v41

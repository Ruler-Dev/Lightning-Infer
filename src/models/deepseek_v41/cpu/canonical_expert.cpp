#if defined(__FAST_MATH__)
#    error Canonical expert requires strict floating-point compilation.
#endif

#if defined(_MSC_VER)
#    pragma float_control(precise, on, push)
#    pragma fp_contract(off)
#elif defined(__clang__)
#    pragma STDC FENV_ACCESS ON
#    pragma clang fp contract(off)
#    pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#    pragma GCC push_options
#    pragma GCC optimize("no-fast-math", "fp-contract=off", "rounding-math")
#endif

#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "ops/moe_gates/portable_silu.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41::cpu {
namespace {

std::size_t checked_product(std::size_t first, std::size_t second) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (second && first > maximum / second) {
        throw std::invalid_argument("canonical expert extent exceeds addressable storage");
    }
    return first * second;
}

std::span<const std::byte> packed_view(const Weight& weight) {
    if ((weight.qtype != QType::GGUF_IQ1_M && weight.qtype != QType::GGUF_IQ2_XXS &&
         weight.qtype != QType::GGUF_IQ2_XS) ||
        weight.layout != QuantLayout::GgufBlocks || weight.n <= 0 || weight.k <= 0 ||
        weight.k % 256 || !weight.payload || !weight.qdata || weight.scales || weight.qhigh ||
        weight.high_plane_bytes) {
        throw std::invalid_argument(
            "canonical expert requires original packed IQ1_M/IQ2 weight views");
    }
    const auto row_bytes = checked_product(static_cast<std::size_t>(weight.k) / 256,
                                           gguf_block_shape(weight.qtype).bytes);
    const auto bytes     = checked_product(static_cast<std::size_t>(weight.n), row_bytes);
    const auto parent    = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin     = reinterpret_cast<std::uintptr_t>(weight.qdata);
    if (weight.payload_bytes > std::numeric_limits<std::uintptr_t>::max() - parent ||
        begin < parent || begin - parent > weight.payload_bytes ||
        bytes > weight.payload_bytes - (begin - parent)) {
        throw std::invalid_argument("canonical expert packed view exceeds its host payload");
    }
    return {static_cast<const std::byte*>(weight.qdata), bytes};
}

bool overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) noexcept {
    const auto first_address  = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_bytes
                                           : first_address - second_address < second_bytes;
}

std::uint16_t round_bf16(float value) noexcept {
    auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return 0x7FFFU; }
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float widen_bf16(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

} // namespace

void canonical_expert_avx2(const Weight& gate, const Weight& up, const Weight& down,
                           std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                           std::size_t tokens_t, float swiglu_limit, unsigned workers,
                           bool fast_blocks) {
    const auto gate_bytes = packed_view(gate);
    const auto up_bytes   = packed_view(up);
    const auto down_bytes = packed_view(down);
    if (gate.n != up.n || gate.k != up.k || down.k != gate.n || down.n != gate.k || !tokens_t ||
        !workers || workers > canonical_projection_max_workers || !std::isfinite(swiglu_limit) ||
        swiglu_limit <= 0) {
        throw std::invalid_argument("canonical expert requires gate/up [M,K], down [K,M], T>0, "
                                    "positive finite limit, workers 1..6");
    }
    const auto columns        = static_cast<std::size_t>(gate.k);
    const auto width          = static_cast<std::size_t>(gate.n);
    const auto count          = checked_product(columns, tokens_t);
    const auto input_bytes    = checked_product(count, sizeof(std::uint16_t));
    const auto output_bytes   = checked_product(count, sizeof(float));
    const auto input_address  = reinterpret_cast<std::uintptr_t>(input_tk.data());
    const auto output_address = reinterpret_cast<std::uintptr_t>(output_tn.data());
    if (input_tk.size() != count || output_tn.size() != count || !input_tk.data() ||
        !output_tn.data() || input_address % alignof(std::uint16_t) ||
        output_address % alignof(float) ||
        input_address > std::numeric_limits<std::uintptr_t>::max() - input_bytes ||
        output_address > std::numeric_limits<std::uintptr_t>::max() - output_bytes ||
        overlaps(input_tk.data(), input_bytes, output_tn.data(), output_bytes)) {
        throw std::invalid_argument(
            "canonical expert requires exact disjoint BF16/FP32 [K,T] spans");
    }
    for (const auto packed : {gate_bytes, up_bytes, down_bytes}) {
        if (overlaps(packed.data(), packed.size(), input_tk.data(), input_bytes) ||
            overlaps(packed.data(), packed.size(), output_tn.data(), output_bytes)) {
            throw std::invalid_argument("canonical expert weights must not alias activations");
        }
    }
    if (!canonical_projection_avx2_available()) {
        throw std::runtime_error("canonical expert requires AVX2 and OS YMM state support");
    }

    constexpr std::size_t tile_tokens = 6;
    const auto scratch_count          = checked_product(width, std::min(tile_tokens, tokens_t));
    std::vector<float> gate_scratch(scratch_count);
    std::vector<float> up_scratch(scratch_count);
    std::vector<std::uint16_t> activation_scratch(scratch_count);
    const detail::CanonicalFloatEnvironment environment;
    for (std::size_t first_token = 0; first_token < tokens_t;) {
        const auto token_count = std::min(tile_tokens, tokens_t - first_token);
        const auto elements    = width * token_count;
        const auto input       = input_tk.subspan(first_token * columns, token_count * columns);
        const auto gates       = std::span(gate_scratch).first(elements);
        const auto ups         = std::span(up_scratch).first(elements);
        const auto activation  = std::span(activation_scratch).first(elements);
        canonical_projection_avx2(gate.qtype, gate_bytes, input, gates, width, columns, token_count,
                                  workers, fast_blocks);
        canonical_projection_avx2(up.qtype, up_bytes, input, ups, width, columns, token_count,
                                  workers, fast_blocks);
        for (std::size_t index = 0; index < elements; ++index) {
            const float gate_value = widen_bf16(round_bf16(gates[index]));
            const float up_value   = widen_bf16(round_bf16(ups[index]));
            const float product    = ops::portable_silu(std::fmin(gate_value, swiglu_limit)) *
                                     std::fmin(std::fmax(up_value, -swiglu_limit), swiglu_limit);
            activation[index]      = round_bf16(product);
        }
        canonical_projection_avx2(down.qtype, down_bytes, activation,
                                  output_tn.subspan(first_token * columns, token_count * columns),
                                  columns, width, token_count, workers, fast_blocks);
        first_token += token_count;
    }
}

} // namespace infernix::models::deepseek_v41::cpu

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif

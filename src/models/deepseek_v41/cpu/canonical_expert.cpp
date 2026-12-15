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
#include "models/deepseek_v41/cpu/canonical_fused.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "ops/moe_gates/portable_silu.h"

#include <algorithm>
#include <array>
#include <atomic>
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

struct ExpertShape {
    std::size_t columns; // K (hidden)
    std::size_t width;   // M (intermediate)
};

// Validates one expert's weights, spans and limit; returns its shape.
ExpertShape validate_expert(const Weight& gate, const Weight& up, const Weight& down,
                            std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                            std::size_t tokens_t, float swiglu_limit, unsigned workers) {
    const auto gate_bytes = packed_view(gate);
    const auto up_bytes   = packed_view(up);
    const auto down_bytes = packed_view(down);
    if (gate.n != up.n || gate.k != up.k || down.k != gate.n || down.n != gate.k || !tokens_t ||
        !workers || workers > canonical_projection_max_workers || !std::isfinite(swiglu_limit) ||
        swiglu_limit <= 0) {
        throw std::invalid_argument("canonical expert requires gate/up [M,K], down [K,M], T>0, "
                                    "positive finite limit, workers 1..11");
    }
    const auto columns        = static_cast<std::size_t>(gate.k);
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
    return {columns, static_cast<std::size_t>(gate.n)};
}

// The original tile path: three fork-join projections and a serial scalar SwiGLU.
void tile_expert(const Weight& gate, const Weight& up, const Weight& down,
                 std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                 std::size_t tokens_t, float swiglu_limit, unsigned workers, bool fast_blocks) {
    const auto gate_bytes = packed_view(gate);
    const auto up_bytes   = packed_view(up);
    const auto down_bytes = packed_view(down);
    const auto columns    = static_cast<std::size_t>(gate.k);
    const auto width      = static_cast<std::size_t>(gate.n);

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

struct FusedJob {
    detail::FusedMatrixView gate, up, down;
    const float* input; // widened BF16 input [T,K]
    float* activation;  // widened BF16 activation [T,M]
    float* output;      // FP32 [T,K]
};

struct FusedExpertRound {
    const FusedJob* jobs;
    std::size_t columns, width, tokens;
    std::size_t gate_up_rows, down_rows, gate_up_items, down_items;
    std::size_t prefetch_rows;
    float limit;
    bool batch_reuse;
};

void fused_gate_up_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const FusedExpertRound*>(context);
    const auto& job   = round.jobs[item / round.gate_up_items];
    const auto first  = item % round.gate_up_items * round.gate_up_rows;
    const auto last   = std::min(round.width, first + round.gate_up_rows);
    detail::fused_gate_up_rows_avx2(job.gate, job.up, job.input, round.tokens, first, last,
                                    round.limit, job.activation, round.width, round.prefetch_rows,
                                    round.batch_reuse);
}

void fused_down_item(const void* context, std::size_t item) noexcept {
    const auto& round = *static_cast<const FusedExpertRound*>(context);
    const auto& job   = round.jobs[item / round.down_items];
    const auto first  = item % round.down_items * round.down_rows;
    const auto last   = std::min(round.columns, first + round.down_rows);
    detail::fused_projection_rows_avx2(job.down, job.activation, round.tokens, first, last,
                                       job.output, round.columns, 0, round.prefetch_rows,
                                       round.batch_reuse);
}

detail::FusedMatrixView fused_view(const Weight& weight) {
    const auto bytes = packed_view(weight);
    return {weight.qtype, bytes.data(), static_cast<std::size_t>(weight.k),
            bytes.size() / static_cast<std::size_t>(weight.n)};
}

void fused_experts(std::span<const CanonicalExpertJob> jobs, ExpertShape shape,
                   std::size_t tokens_t, float swiglu_limit, unsigned workers, bool batch_reuse) {
    if (!canonical_fused_avx2_available()) {
        throw std::runtime_error(
            "fused canonical expert requires AVX2, FMA, BMI2 and OS YMM state");
    }
    const auto options     = canonical_team_options();
    const auto input_count = checked_product(shape.columns, tokens_t);
    const auto width_count = checked_product(shape.width, tokens_t);
    thread_local std::vector<float> inputs;
    thread_local std::vector<float> activations;
    thread_local std::vector<FusedJob> fused;
    inputs.resize(checked_product(input_count, jobs.size()));
    activations.resize(checked_product(width_count, jobs.size()));
    fused.resize(jobs.size());
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job      = jobs[index];
        const float* widened = inputs.data() + index * input_count;
        if (index && job.input_tk.data() == jobs[index - 1].input_tk.data()) {
            widened = fused[index - 1].input; // same layer input: widen once
        } else {
            detail::widen_bf16_avx2(job.input_tk.data(), input_count,
                                    inputs.data() + index * input_count);
        }
        fused[index] = {fused_view(job.gate), fused_view(job.up), fused_view(job.down), widened,
                        activations.data() + index * width_count, job.output_tn.data()};
    }
    const auto gate_up_rows =
        std::min<std::size_t>(options.gate_up_rows, detail::fused_gate_up_max_rows);
    const auto down_rows = static_cast<std::size_t>(options.down_rows);
    const FusedExpertRound round{fused.data(),
                                 shape.columns,
                                 shape.width,
                                 tokens_t,
                                 gate_up_rows,
                                 down_rows,
                                 shape.width / gate_up_rows + (shape.width % gate_up_rows != 0),
                                 shape.columns / down_rows + (shape.columns % down_rows != 0),
                                 options.prefetch_rows,
                                 swiglu_limit,
                                 batch_reuse};
    const std::array phases{
        detail::TeamPhase{round.gate_up_items * jobs.size(), fused_gate_up_item, &round},
        detail::TeamPhase{round.down_items * jobs.size(), fused_down_item, &round}};
    const auto most_items = std::max(phases[0].items, phases[1].items);
    const detail::CanonicalFloatEnvironment environment;
    detail::team_run(static_cast<unsigned>(std::min<std::size_t>(workers, most_items)), phases);
}

std::atomic<int>& default_kernel_state() {
    static std::atomic<int> state{-1};
    return state;
}

std::atomic<int>& default_batch_reuse_state() {
    static std::atomic<int> state{-1};
    return state;
}

} // namespace

CanonicalCpuKernel canonical_cpu_default_kernel() {
    auto& state = default_kernel_state();
    auto value  = state.load(std::memory_order_acquire);
    if (value < 0) {
        value        = detail::environment_flag("INFERNIX_DEEPSEEK_CPU_FUSED", false) ? 1 : 0;
        int expected = -1;
        if (!state.compare_exchange_strong(expected, value, std::memory_order_acq_rel)) {
            value = expected;
        }
    }
    return value ? CanonicalCpuKernel::fused : CanonicalCpuKernel::tile;
}

void set_canonical_cpu_default_kernel(CanonicalCpuKernel kernel) {
    default_kernel_state().store(kernel == CanonicalCpuKernel::fused ? 1 : 0,
                                 std::memory_order_release);
}

bool canonical_cpu_default_batch_reuse() {
    auto& state = default_batch_reuse_state();
    auto value  = state.load(std::memory_order_acquire);
    if (value < 0) {
        value = detail::environment_flag("INFERNIX_DEEPSEEK_CPU_BATCH_REUSE", false) ? 1 : 0;
        int expected = -1;
        if (!state.compare_exchange_strong(expected, value, std::memory_order_acq_rel)) {
            value = expected;
        }
    }
    return value != 0;
}

void set_canonical_cpu_default_batch_reuse(bool enabled) {
    default_batch_reuse_state().store(enabled ? 1 : 0, std::memory_order_release);
}

void canonical_experts_avx2(std::span<const CanonicalExpertJob> jobs, std::size_t tokens_t,
                            float swiglu_limit, const CanonicalExpertOptions& options) {
    if (jobs.empty()) { return; }
    if (options.kernel != CanonicalCpuKernel::tile && options.kernel != CanonicalCpuKernel::fused) {
        throw std::invalid_argument("canonical expert: unknown CPU kernel");
    }
    ExpertShape shape{};
    for (std::size_t index = 0; index < jobs.size(); ++index) {
        const auto& job     = jobs[index];
        const auto current  = validate_expert(job.gate, job.up, job.down, job.input_tk,
                                              job.output_tn, tokens_t, swiglu_limit,
                                              options.workers);
        if (index && (current.columns != shape.columns || current.width != shape.width)) {
            throw std::invalid_argument("canonical experts of one call must share K and M");
        }
        shape                   = current;
        const auto output_bytes = job.output_tn.size() * sizeof(float);
        for (std::size_t other = 0; other < jobs.size(); ++other) {
            if (other == index) { continue; }
            const auto& peer = jobs[other];
            if (overlaps(job.output_tn.data(), output_bytes, peer.output_tn.data(),
                         peer.output_tn.size() * sizeof(float)) ||
                overlaps(job.output_tn.data(), output_bytes, peer.input_tk.data(),
                         peer.input_tk.size() * sizeof(std::uint16_t))) {
                throw std::invalid_argument("canonical expert outputs must not alias other jobs");
            }
            for (const auto* weight : {&peer.gate, &peer.up, &peer.down}) {
                const auto packed = packed_view(*weight);
                if (overlaps(job.output_tn.data(), output_bytes, packed.data(), packed.size())) {
                    throw std::invalid_argument("canonical expert outputs must not alias weights");
                }
            }
        }
    }
    if (!canonical_projection_avx2_available()) {
        throw std::runtime_error("canonical expert requires AVX2 and OS YMM state support");
    }
    if (options.kernel == CanonicalCpuKernel::fused) {
        fused_experts(jobs, shape, tokens_t, swiglu_limit, options.workers, options.batch_reuse);
        return;
    }
    for (const auto& job : jobs) {
        tile_expert(job.gate, job.up, job.down, job.input_tk, job.output_tn, tokens_t,
                    swiglu_limit, options.workers, options.fast_blocks);
    }
}

void canonical_expert_avx2(const Weight& gate, const Weight& up, const Weight& down,
                           std::span<const std::uint16_t> input_tk, std::span<float> output_tn,
                           std::size_t tokens_t, float swiglu_limit, unsigned workers,
                           bool fast_blocks) {
    const CanonicalExpertJob job{gate, up, down, input_tk, output_tn};
    canonical_experts_avx2({&job, 1}, tokens_t, swiglu_limit,
                           {workers, fast_blocks, canonical_cpu_default_kernel(),
                            canonical_cpu_default_batch_reuse()});
}

} // namespace infernix::models::deepseek_v41::cpu

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif
